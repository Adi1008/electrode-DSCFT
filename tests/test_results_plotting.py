import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.quiver import Quiver

from electrode_DSCFT import SolvationResult
from electrode_DSCFT import plotting


@pytest.fixture(autouse=True)
def _disable_tex(monkeypatch):
    monkeypatch.setattr(plotting, "rc", lambda *args, **kwargs: None)


def _has_quiver(ax):
    return any(isinstance(artist, Quiver) for artist in ax.collections)


@pytest.fixture
def sample_result():
    grid = {
        "x": np.array(
            [[0.0, 1.0, 2.0], [0.0, 1.0, 2.0], [0.0, 1.0, 2.0]], dtype=float
        ),
        "z": np.array(
            [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], dtype=float
        ),
        "ion1_center_z": 3.0,
        "ion1_radius": 1e-10,
        "ion2_charge": 0.0,
    }
    volume_fractions = {
        "water": np.full((3, 3), 0.4, dtype=float),
        "meoh": np.full((3, 3), 0.35, dtype=float),
        "mecn": np.full((3, 3), 0.25, dtype=float),
    }
    field_dir_x = np.array(
        [[0.0, 0.3, 0.6], [0.0, 0.3, 0.6], [0.0, 0.3, 0.6]], dtype=float
    )
    fields = {
        "eps_par_eq": np.array(
            [[3.0, 3.2, 3.4], [3.1, 3.3, 3.5], [3.2, 3.4, 3.6]], dtype=float
        ),
        "eps_perp_eq": np.array(
            [[1.5, 1.6, 1.7], [1.4, 1.5, 1.6], [1.3, 1.4, 1.5]], dtype=float
        ),
        "field_dir_x": field_dir_x,
        "field_dir_z": np.sqrt(1.0 - field_dir_x**2),
    }
    return SolvationResult(
        kind="equilibrium",
        energy_kcal_mol=0.0,
        grid=grid,
        fields=fields,
        volume_fractions=volume_fractions,
    )


def test_volume_fraction_accessor_behaves_like_mapping(sample_result):
    assert set(sample_result.volume_fractions) == {"water", "meoh", "mecn"}
    np.testing.assert_allclose(
        sample_result.volume_fractions["water"],
        sample_result.volume_fractions("water"),
    )
    assert sample_result.volume_fractions("all") is sample_result.volume_fractions


def test_volume_fraction_accessor_returns_ordered_subset(sample_result):
    subset = sample_result.volume_fractions(["mecn", "water"])

    assert list(subset) == ["mecn", "water"]
    np.testing.assert_allclose(subset["mecn"], sample_result.volume_fractions["mecn"])
    np.testing.assert_allclose(subset["water"], sample_result.volume_fractions["water"])


def test_volume_fraction_accessor_invalid_name_raises(sample_result):
    with pytest.raises(KeyError, match="Unknown solvent 'dmso'"):
        sample_result.volume_fractions("dmso")


def test_volume_fraction_alias_matches_accessor(sample_result):
    np.testing.assert_allclose(
        sample_result.volume_fraction("water"),
        sample_result.volume_fractions("water"),
    )


def test_plot_volume_fractions_all_solvents(sample_result):
    fig = plotting.plot_volume_fractions(sample_result, sample_result.volume_fractions)

    assert len(fig.axes) == 4
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["water", "meoh", "mecn"]
    plt.close(fig)


def test_plot_volume_fractions_single_solvent(sample_result):
    fig = plotting.plot_volume_fractions(sample_result, sample_result.volume_fractions("water"))

    assert len(fig.axes) == 2
    assert fig.axes[0].get_title() == ""
    plt.close(fig)


def test_plot_volume_fractions_subset_preserves_order(sample_result):
    fig = plotting.plot_volume_fractions(
        sample_result,
        sample_result.volume_fractions(["mecn", "water"]),
    )

    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["mecn", "water"]
    plt.close(fig)


def test_plot_volume_fractions_result_only_call_defaults_to_all(sample_result):
    fig = plotting.plot_volume_fractions(sample_result)

    assert len(fig.axes) == 4
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["water", "meoh", "mecn"]
    plt.close(fig)


def _pixel_rgb(fig, ax, x, z):
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba())
    column, row = ax.transData.transform((x, z))
    return image[image.shape[0] - 1 - int(row), int(column), :3] / 255.0


def test_plot_volume_fractions_paints_saturated_region(sample_result):
    """A solvent that fully displaces the others is drawn, not left blank."""
    water = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.4, 0.4, 0.4]])
    fig = plotting.plot_volume_fractions(
        sample_result, {"water": water, "meoh": 1.0 - water}
    )
    cmap = plt.get_cmap("viridis")

    # (1.0, 0.5) lies inside the region where water is exactly 1 and meoh 0.
    np.testing.assert_allclose(
        _pixel_rgb(fig, fig.axes[0], 1.0, 0.5), cmap(1.0)[:3], atol=0.02
    )
    np.testing.assert_allclose(
        _pixel_rgb(fig, fig.axes[1], 1.0, 0.5), cmap(0.0)[:3], atol=0.02
    )
    plt.close(fig)


def test_plot_fields_saturates_values_outside_fixed_range(sample_result):
    fig = plotting.plot_fields(
        sample_result, sample_result.fields["eps_par_eq"], fixed_range=(3.25, 3.35)
    )
    cmap = plt.get_cmap("viridis")

    # eps_par_eq is 3.15 at (0.5, 0.5) and 3.45 at (1.5, 1.5).
    np.testing.assert_allclose(
        _pixel_rgb(fig, fig.axes[0], 0.5, 0.5), cmap(0.0)[:3], atol=0.02
    )
    np.testing.assert_allclose(
        _pixel_rgb(fig, fig.axes[0], 1.5, 1.5), cmap(1.0)[:3], atol=0.02
    )
    plt.close(fig)


def test_plot_fields_single_array_returns_plot_and_colorbar(sample_result):
    fig = plotting.plot_fields(sample_result, sample_result.fields["eps_par_eq"], title="Dielectric")

    assert len(fig.axes) == 2
    assert fig.axes[0].get_title() == "Dielectric"
    plt.close(fig)


def test_plot_fields_mapping_returns_shared_colorbar(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        {
            "parallel": sample_result.fields["eps_par_eq"],
            "perpendicular": sample_result.fields["eps_perp_eq"],
        },
    )

    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["parallel", "perpendicular"]
    plt.close(fig)


def test_plot_fields_full_left_preserves_expected_bounds(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        sample_result.fields["eps_par_eq"],
        full=True,
        electrode_position="left",
    )

    np.testing.assert_allclose(fig.axes[0].get_xlim(), (-2.0, 10.0))
    np.testing.assert_allclose(fig.axes[0].get_ylim(), (-6.0, 6.0))
    plt.close(fig)


def test_plot_fields_colorbar_matches_cropped_plot_height(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        sample_result.fields["eps_par_eq"],
        full=True,
        electrode_position="left",
        x_range=(-4.0, 4.0),
        y_range=(-2.0, 8.0),
        colorbar_label=r"$\varepsilon_\mathrm{r}$",
    )
    fig.canvas.draw()

    plot_height = fig.axes[0].get_position().height
    colorbar_height = fig.axes[-1].get_position().height

    np.testing.assert_allclose(colorbar_height, plot_height)
    plt.close(fig)


def test_plot_fields_returned_figure_can_set_text_size(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        sample_result.fields["eps_par_eq"],
        colorbar_label=r"$\varepsilon_\mathrm{r}$",
    )

    returned = fig.set_text_size(16)

    assert returned is fig
    assert fig.axes[0].xaxis.label.get_size() == 16
    assert fig.axes[0].yaxis.label.get_size() == 16
    assert fig.axes[-1].yaxis.label.get_size() == 16
    assert fig.axes[0].get_xticklabels()[0].get_size() == 16
    assert fig.axes[-1].get_yticklabels()[0].get_size() == 16
    plt.close(fig)


def test_plot_fields_can_overlay_field_direction(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        sample_result.fields["eps_par_eq"],
        show_field_direction=True,
        quiver_spacing=1,
    )

    assert _has_quiver(fig.axes[0])
    np.testing.assert_allclose(fig.axes[0].get_xlim(), (0.0, 6.0))
    np.testing.assert_allclose(fig.axes[0].get_ylim(), (-2.0, 10.0))
    plt.close(fig)


def test_plot_fields_result_input_can_overlay_field_direction(sample_result):
    fig = plotting.plot_fields(
        sample_result,
        sample_result.fields["eps_par_eq"],
        show_field_direction=True,
        quiver_spacing=1,
    )

    assert _has_quiver(fig.axes[0])
    plt.close(fig)


def test_plot_volume_fractions_can_overlay_field_direction(sample_result):
    fig = plotting.plot_volume_fractions(
        sample_result,
        sample_result.volume_fractions("water"),
        show_field_direction=True,
        quiver_spacing=1,
    )

    assert _has_quiver(fig.axes[0])
    plt.close(fig)


def test_plot_dielectric_tensor_titles(sample_result):
    fig = plotting.plot_dielectric_tensor(sample_result)

    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes[:-1]] == [
        r"$\varepsilon_{\parallel}$",
        r"$\varepsilon_{\perp}$",
    ]
    plt.close(fig)


def test_plot_dielectric_tensor_can_overlay_field_direction(sample_result):
    fig = plotting.plot_dielectric_tensor(
        sample_result,
        show_field_direction=True,
        quiver_spacing=1,
    )

    assert _has_quiver(fig.axes[0])
    assert _has_quiver(fig.axes[1])
    plt.close(fig)


def test_plot_dielectric_anisotropy_uses_symmetric_ticks_and_keeps_bounds(
    sample_result,
):
    fig = plotting.plot_dielectric_anisotropy(
        sample_result,
        show_field_direction=True,
        quiver_spacing=1,
    )
    ticks = fig.axes[-1].get_yticks()

    assert len(fig.axes) == 2
    assert len(ticks) == 7
    np.testing.assert_allclose(ticks, -ticks[::-1])
    np.testing.assert_allclose(fig.axes[0].get_xlim(), (0.0, 6.0))
    np.testing.assert_allclose(fig.axes[0].get_ylim(), (-2.0, 10.0))
    plt.close(fig)


def test_plot_dielectric_electrode_frame_titles_and_colorbar(sample_result):
    fig = plotting.plot_dielectric_electrode_frame(sample_result)

    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes[:-1]] == [
        r"$\varepsilon_{\perp}$ (normal)",
        r"$\varepsilon_{\parallel}$ (parallel)",
    ]
    assert fig.axes[-1].get_ylabel() == r"$\varepsilon$"
    plt.close(fig)


def test_electrode_frame_does_not_rotate_stored_tensor_twice(sample_result, monkeypatch):
    """Stored xx and zz already describe the electrode frame."""
    captured = {}
    def capture(result, values, **kwargs):
        captured.update(values)
    monkeypatch.setattr(plotting, 'plot_fields', capture)
    plotting.plot_dielectric_electrode_frame(sample_result)
    np.testing.assert_array_equal(captured[r'$\varepsilon_{\perp}$ (normal)'],
                                  sample_result.fields['eps_perp_eq'])
    np.testing.assert_array_equal(captured[r'$\varepsilon_{\parallel}$ (parallel)'],
                                  sample_result.fields['eps_par_eq'])
