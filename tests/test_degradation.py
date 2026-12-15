"""Depth-to-diameter by photoclinometry, against synthetic craters of known depth."""

from __future__ import annotations

import numpy as np
import pytest

from marscrater.degradation import Grade, depth_ratio_from_image, estimate_haze, grade
from marscrater.render import Sun
from marscrater.synth import make_scene


@pytest.mark.parametrize("ktd", [0.0, 0.004, 0.012, 0.03])
@pytest.mark.parametrize("incidence", [45.0, 65.0])
def test_depth_ratio_of_isolated_crater(ktd: float, incidence: float) -> None:
    """Known haze, no terrain: d/D within 15 % (shadowed walls give a lower bound only)."""
    sun = Sun(incidence, 270.0)
    scene = make_scene(
        shape=(512, 512),
        sun=sun,
        diameters_m=np.array([100.0]),
        kappa_t_over_d2=np.array([ktd]),
        terrain_relief_m=0.0,
        albedo_rms=0.0,
        noise_rms=0.0,
        haze=0.15,
        seed=1,
        edge_margin=2.6,
    )
    c = scene.craters[0]
    est = depth_ratio_from_image(scene.image, 1.0, sun, c.row, c.col, c.diameter_m, haze=0.15)
    assert est == pytest.approx(c.depth_ratio, rel=0.15)


def test_depth_ratio_on_textured_terrain_ranks_degradation() -> None:
    """With brain-coral texture, albedo noise and pixel noise, fresh craters still measure deeper
    than heavily degraded ones, and the median error stays under 25 %."""
    sun = Sun(55.0, 270.0)
    est, true = [], []
    for seed in range(4):
        scene = make_scene(
            shape=(1024, 1024),
            sun=sun,
            diameters_m=np.array([80.0, 120.0, 160.0, 200.0]),
            kappa_t_over_d2=np.array([0.0, 0.03, 0.004, 0.012])[np.roll(np.arange(4), seed)],
            seed=seed,
            edge_margin=2.6,
        )
        for c in scene.craters:
            est.append(
                depth_ratio_from_image(scene.image, 1.0, sun, c.row, c.col, c.diameter_m, haze=0.15)
            )
            true.append(c.depth_ratio)
    est_a, true_a = np.array(est), np.array(true)
    assert np.median(np.abs(est_a / true_a - 1)) < 0.25
    assert np.corrcoef(est_a, true_a)[0, 1] > 0.7


def test_haze_from_shadows() -> None:
    sun = Sun(65.0, 270.0)
    scene = make_scene(
        shape=(512, 512),
        sun=sun,
        diameters_m=np.array([100.0, 140.0]),
        kappa_t_over_d2=np.array([0.0, 0.0]),
        terrain_relief_m=0.0,
        albedo_rms=0.0,
        noise_rms=0.0,
        haze=0.2,
        seed=4,
    )
    craters = [(c.row, c.col, c.diameter_m) for c in scene.craters]
    assert estimate_haze(scene.image, 1.0, craters) == pytest.approx(0.2, abs=0.03)


def test_grades_follow_morgan2025() -> None:
    """Heavily degraded: more than 50 % loss of the fresh 1:5 depth (Morgan et al. 2025)."""
    assert grade(0.19) is Grade.FRESH
    assert grade(0.12) is Grade.MODERATE
    assert grade(0.09) is Grade.HEAVY
    with pytest.raises(ValueError):
        grade(-0.1)
