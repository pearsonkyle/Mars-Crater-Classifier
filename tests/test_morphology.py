"""Crater topography and diffusive degradation against analytic results."""

from __future__ import annotations

import numpy as np
import pytest

from marscrater.morphology import (
    FRESH_DEPTH_RATIO,
    crater_dem,
    depth_ratio_after_diffusion,
    diffuse,
    measure_depth_ratio,
)


def test_fresh_crater_has_the_fresh_depth_ratio() -> None:
    z = crater_dem(size=257, pixel_m=1.0, diameter_m=80.0)
    assert measure_depth_ratio(z, 1.0, 80.0) == pytest.approx(FRESH_DEPTH_RATIO, rel=0.03)


def test_diffusion_of_gaussian_is_exact() -> None:
    """A Gaussian bump of variance s^2 diffuses to variance s^2 + 2 kappa t, volume conserved."""
    n, s, kt = 256, 6.0, 5.0
    y, x = np.mgrid[:n, :n] - n / 2
    z0 = np.exp(-(x**2 + y**2) / (2 * s**2))
    z1 = diffuse(z0, pixel_m=1.0, kappa_t_m2=kt)
    s2 = s**2 + 2 * kt
    expected = (s**2 / s2) * np.exp(-(x**2 + y**2) / (2 * s2))
    assert z1 == pytest.approx(expected, abs=1e-9)
    assert z1.sum() == pytest.approx(z0.sum(), rel=1e-12)


def test_depth_ratio_decreases_monotonically_with_diffusion() -> None:
    d = 60.0
    ratios = [depth_ratio_after_diffusion(d, kt) for kt in (0.0, 10.0, 40.0, 120.0, 400.0)]
    assert ratios[0] == pytest.approx(FRESH_DEPTH_RATIO, rel=0.03)
    assert all(a > b for a, b in zip(ratios, ratios[1:], strict=False))
    # Diffusion scales with D^2: the same kappa*t/D^2 gives the same d/D at any size.
    assert depth_ratio_after_diffusion(30.0, 10.0) == pytest.approx(
        depth_ratio_after_diffusion(120.0, 160.0), rel=0.03
    )


def test_input_validation() -> None:
    with pytest.raises(ValueError):
        crater_dem(size=64, pixel_m=1.0, diameter_m=-5.0)
    with pytest.raises(ValueError):
        diffuse(np.zeros((8, 8)), pixel_m=1.0, kappa_t_m2=-1.0)
