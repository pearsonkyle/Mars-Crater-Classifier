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


# ---- measuring: rim diameter and depth in metres ------------------------------------------
from marscrater.topography import measure_crater, profile_features  # noqa: E402


@pytest.mark.parametrize("diameter", [40.0, 120.0])
@pytest.mark.parametrize("guess", [(0.0, 0.0, 1.0), (4.0, -3.0, 1.25), (-3.0, 2.0, 0.8)])
def test_measure_recovers_rim_diameter_and_depth(diameter: float, guess) -> None:
    # Analytic fresh crater: rim crest at r = R, rim-to-floor depth 0.2 D exactly.
    z = crater_dem(N, PX, diameter)
    dr, dc, f = guess
    m = measure_crater(z, PX, C + dr * diameter / 40, C + dc * diameter / 40, f * diameter)
    assert m.valid
    assert m.diameter_m == pytest.approx(diameter, rel=0.05)
    assert m.depth_m == pytest.approx(0.2 * diameter, rel=0.05)
    # Rim above the ground at 1.6-2.4 R, where the ejecta blanket still stands about 0.005 D.
    from marscrater.morphology import crater_profile

    ground = np.median(crater_profile(np.linspace(1.6, 2.4, 200)))
    # Within 10 %: at 20 posts per radius bilinear sampling rounds the rim's cusp (40 m: -9 %).
    assert m.rim_height_m == pytest.approx((0.04 - ground) * diameter, rel=0.10)
    assert abs(m.row - C) < 0.05 * diameter and abs(m.col - C) < 0.05 * diameter


def test_measure_on_tilted_ground_and_off_grid() -> None:
    y, x = np.mgrid[:N, :N].astype(float)
    z = crater_dem(N, PX, 100.0) + 0.1 * x
    m = measure_crater(z, PX, C, C, 100.0)
    assert m.depth_m == pytest.approx(20.0, rel=0.05)
    assert not measure_crater(z, PX, 20.0, C, 100.0).valid


def test_profile_features_do_not_depend_on_size_or_pixel() -> None:
    a = profile_features(crater_dem(N, PX, 60.0), PX, C, C, 60.0)
    b = profile_features(crater_dem(N, 2.0, 240.0), 2.0, C, C, 240.0)
    assert a.shape == b.shape and np.all(np.isfinite(a))
    assert np.allclose(a, b, atol=0.01)


def test_profile_features_of_fresh_crater_follow_the_profile() -> None:
    f = profile_features(crater_dem(N, PX, 100.0), PX, C, C, 100.0)
    # The first 12 values: azimuthal mean height / D at r/R = 0.1 ... 2.3, ground removed.
    from marscrater.morphology import crater_profile

    r = np.linspace(0.1, 2.3, 12)
    ground = np.median(crater_profile(np.linspace(1.6, 2.4, 50)))
    assert np.allclose(f[:12], crater_profile(r) - ground, atol=0.01)
    assert np.all(f[12:16] < 0.005)  # no spread across azimuths for a circular crater
