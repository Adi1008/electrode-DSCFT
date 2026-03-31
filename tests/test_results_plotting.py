import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from electrode_DSCFT import SolvationResult
from electrode_DSCFT import plotting


@pytest.fixture(autouse=True)
def _disable_tex(monkeypatch):
    monkeypatch.setattr(plotting, "rc", lambda *args, **kwargs: None)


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
    return SolvationResult(
        kind="equilibrium",
        energy_kcal_mol=0.0,
        grid=grid,
        fields={},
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
    fig = plotting.plot_volume_fractions(
        sample_result.grid, sample_result.volume_fractions
    )

    assert len(fig.axes) == 4
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["water", "meoh", "mecn"]
    plt.close(fig)


def test_plot_volume_fractions_single_solvent(sample_result):
    fig = plotting.plot_volume_fractions(
        sample_result.grid, sample_result.volume_fractions("water")
    )

    assert len(fig.axes) == 2
    assert fig.axes[0].get_title() == ""
    plt.close(fig)


def test_plot_volume_fractions_subset_preserves_order(sample_result):
    fig = plotting.plot_volume_fractions(
        sample_result.grid,
        sample_result.volume_fractions(["mecn", "water"]),
    )

    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes[:-1]] == ["mecn", "water"]
    plt.close(fig)


def test_plot_volume_fractions_result_only_call_is_unsupported(sample_result):
    with pytest.raises(TypeError):
        plotting.plot_volume_fractions(sample_result)
