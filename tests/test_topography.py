"""Crater test from topography against analytic craters, tilted ground and synthetic brain coral."""

import numpy as np
import pytest

from marscrater.morphology import crater_dem, diffuse, measure_depth_ratio
from marscrater.synth import brain_coral_relief
from marscrater.topography import morphometry

N, PX = 512, 1.0
C = (N - 1) / 2


@pytest.mark.parametrize("diameter", [50.0, 120.0])
@pytest.mark.parametrize("kt", [0.0, 0.004, 0.01])
def test_rimmed_craters_pass_with_their_depth(diameter: float, kt: float) -> None:
    z = diffuse(crater_dem(N, PX, diameter), PX, kt * diameter**2)
    m = morphometry(z, PX, C, C, diameter)
    assert m.rim_fraction == 1.0 and m.is_crater() and not m.is_not_crater()
    assert m.depth_ratio == pytest.approx(measure_depth_ratio(z, PX, diameter), rel=0.05)
    assert m.rim_radius_scatter < 0.05


@pytest.mark.parametrize("kt", [0.02, 0.035])
def test_diffused_craters_without_rim_pass_as_circular_bowls(kt: float) -> None:
    z = diffuse(crater_dem(N, PX, 100.0), PX, kt * 100.0**2)
    m = morphometry(z, PX, C, C, 100.0)
    assert m.is_crater()
    assert m.wall_scatter < 0.05 and 0.4 <= m.wall_radius <= 1.1


def test_regional_slope_is_removed() -> None:
    y, x = np.mgrid[:N, :N].astype(float)
    z = crater_dem(N, PX, 100.0) + 0.1 * x * PX + 0.05 * y * PX  # 6 % slope
    m = morphometry(z, PX, C, C, 100.0)
    assert m.rim_fraction == 1.0 and m.is_crater()


def test_flat_ground_and_elongated_trough_are_not_craters() -> None:
    assert morphometry(np.zeros((N, N)), PX, C, C, 100.0).is_not_crater()
    y, x = np.mgrid[:N, :N].astype(float)
    trough = -5.0 * np.exp(-(((x - C) / 150) ** 2) - ((y - C) / 25) ** 2)  # 6:1 hollow, no rim
    m = morphometry(trough, PX, C, C, 100.0)
    assert not m.is_crater() and m.is_not_crater()


def test_brain_coral_rarely_passes() -> None:
    rng = np.random.default_rng(1)
    z = brain_coral_relief((1024, 1024), PX, rng, relief_m=0.5)
    hits = [
        morphometry(z, PX, *rng.uniform(300, 700, 2), d).is_crater()
        for d in (50.0, 100.0, 200.0)
        for _ in range(40)
    ]
    assert np.mean(hits) <= 0.05


def test_lines_off_the_grid_or_through_missing_data_are_invalid() -> None:
    z = crater_dem(N, PX, 100.0)
    assert not morphometry(z, PX, 30.0, C, 100.0).valid
    z[int(C), int(C) + 20] = np.nan
    assert not morphometry(z, PX, C, C, 100.0).valid
    with pytest.raises(ValueError):
        morphometry(z, -1.0, C, C, 100.0)
