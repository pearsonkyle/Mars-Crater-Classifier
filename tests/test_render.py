"""Shading and cast shadows against analytic geometry."""

from __future__ import annotations

import numpy as np
import pytest

from marscrater.render import Sun, hillshade


def test_flat_surface_is_unity() -> None:
    img = hillshade(np.zeros((32, 32)), 1.0, Sun(incidence_deg=60, azimuth_deg=270))
    assert img == pytest.approx(1.0)


@pytest.mark.parametrize("alpha", [5.0, 15.0, 25.0])
def test_plane_tilted_toward_sun(alpha: float) -> None:
    """A plane rising away from the sun faces it: I = cos(i - alpha) / cos(i)."""
    inc = 50.0
    x = np.arange(64, dtype=float)
    z = np.tile(x * np.tan(np.radians(alpha)), (64, 1))  # rises to the east
    img = hillshade(z, 1.0, Sun(incidence_deg=inc, azimuth_deg=270))  # sun in the west
    expect = np.cos(np.radians(inc - alpha)) / np.cos(np.radians(inc))
    assert img[10:-10, 10:-10] == pytest.approx(expect, rel=1e-6)


def test_cast_shadow_length_in_a_pit() -> None:
    """A vertical-walled pit of depth h is shadowed for h * tan(i) from its sunward wall."""
    inc, depth, px = 60.0, 4.0, 0.25
    z = np.zeros((200, 400))
    z[:, 100:300] = -depth
    img = hillshade(z, px, Sun(incidence_deg=inc, azimuth_deg=270), haze=0.1)
    row = img[100, 100:300]
    shadow_m = np.count_nonzero(row < 0.2) * px
    assert shadow_m == pytest.approx(depth * np.tan(np.radians(inc)), abs=2 * px)
    assert row[0] == pytest.approx(0.1)  # shadows hold only the haze
    assert row[-3] == pytest.approx(1.0)  # flat floor clear of the wall's gradient


def test_sun_validation() -> None:
    with pytest.raises(ValueError):
        Sun(incidence_deg=95, azimuth_deg=0)
    with pytest.raises(ValueError):
        hillshade(np.zeros((4, 4)), 1.0, Sun(30, 0), haze=1.5)
